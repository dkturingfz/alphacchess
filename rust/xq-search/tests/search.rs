use xq_core::{encode_action, iccs_to_move, Position, RulesVersion, NUM_ACTIONS};
use xq_nn::{EvalOutput, Evaluator, RandomMlp, UniformEvaluator};
use xq_search::{pick_move, search, Rng, SearchParams};

fn act(m: &str) -> u16 {
    let (f, t) = iccs_to_move(m).unwrap();
    encode_action(f, t)
}

fn pos(fen: &str, moves: &str) -> Position {
    let mut p = Position::from_fen(fen, RulesVersion::V2).unwrap();
    for m in moves.split_whitespace() {
        let (f, t) = iccs_to_move(m).unwrap();
        assert!(p.is_legal(f, t), "{m}");
        p.make_move(f, t);
    }
    p
}

/// Puts a large logit on a fixed set of actions.
struct Scripted(Vec<u16>);
impl Evaluator for Scripted {
    fn evaluate(&mut self, batch: &[&Position]) -> Vec<EvalOutput> {
        batch
            .iter()
            .map(|_| {
                let mut l = vec![0.0; NUM_ACTIONS];
                for &a in &self.0 {
                    l[a as usize] = 8.0;
                }
                EvalOutput {
                    policy_logits: l,
                    value: 0.0,
                }
            })
            .collect()
    }
    fn name(&self) -> String {
        "scripted".into()
    }
}

#[test]
fn finds_mate_in_one() {
    let p = pos("4k4/R8/9/9/9/9/p8/9/9/3K4R w", "");
    let r = search(&p, &mut UniformEvaluator, &SearchParams::default(), 800);
    assert_eq!(r.best_action, Some(act("i0i9")));
    assert!(
        r.stats
            .terminal_visits
            .get("no_legal_moves")
            .copied()
            .unwrap_or(0)
            > 0
    );
    assert!(r.root_q > 0.5, "root q {}", r.root_q);
}

#[test]
fn visit_accounting_is_exact() {
    let p = Position::startpos(RulesVersion::V2);
    for mb in [1, 8, 32, 256] {
        let params = SearchParams {
            minibatch_size: mb,
            ..SearchParams::default()
        };
        let r = search(&p, &mut RandomMlp::new(1, 16, mb), &params, 300);
        assert_eq!(r.stats.playouts, 300);
        let child_sum: u32 = r.children.iter().map(|c| c.visits).sum();
        assert_eq!(child_sum, 299, "root eval + children visits");
        assert_eq!(r.children.len(), 44);
        let psum: f32 = r.children.iter().map(|c| c.prior).sum();
        assert!((psum - 1.0).abs() < 1e-4);
    }
}

/// The search must judge repetitions inside the tree with Pikafish semantics: here the
/// policy pushes both sides into the perpetual-check cycle; the cycle closes inside the
/// tree, Red (the checker) is judged lost at the 2nd occurrence, so the search ends up
/// preferring a non-checking move.
#[test]
fn in_tree_perpetual_check_is_judged() {
    let root = pos("3k5/9/R8/9/9/9/9/9/9/5K3 w", "a7a9 d9d8");
    let cycle = ["a9a8", "d8d9", "a8a9", "d9d8"].map(act).to_vec();
    let r = search(&root, &mut Scripted(cycle), &SearchParams::default(), 3000);
    let perpetual = r
        .stats
        .terminal_visits
        .get("perpetual_check")
        .copied()
        .unwrap_or(0);
    assert!(perpetual > 0, "stats: {:?}", r.stats);
    let checking = r.children.iter().find(|c| c.action == act("a9a8")).unwrap();
    assert!(
        checking.q < 0.0,
        "perpetual-check line must look losing for Red: {}",
        checking.q
    );
}

/// Without the in-tree branch (ply <= i), the root-crossing 2-fold is not a verdict:
/// a root that is itself a 2-fold repeat is not terminal.
#[test]
fn root_two_fold_is_not_terminal() {
    let root = pos(
        "3k5/9/R8/9/9/9/9/9/9/5K3 w",
        "a7a9 d9d8 a9a8 d8d9 a8a9 d9d8",
    );
    assert!(root.outcome().is_none());
    let r = search(&root, &mut UniformEvaluator, &SearchParams::default(), 50);
    assert!(r.best_action.is_some());
}

#[test]
fn random_net_self_play_game_runs_to_the_end() {
    let mut p = Position::startpos(RulesVersion::V2);
    let mut net = RandomMlp::new(3, 16, 16);
    let mut rng = Rng::new(11);
    let params = SearchParams::default();
    let mut plies = 0;
    while p.outcome().is_none() && plies < 400 {
        let r = search(&p, &mut net, &params, 64);
        let a = pick_move(&r, if plies < 30 { 1.0 } else { 0.0 }, &mut rng).unwrap();
        assert!(p.legal_actions().contains(&a));
        let (f, t) = xq_core::decode_action(a);
        p.make_move(f, t);
        plies += 1;
    }
    assert!(plies > 0);
}

/// Terminal leaves backed up while a batch is being gathered must not overshoot the budget.
#[test]
fn visit_budget_exact_with_terminals_and_batches() {
    let p = pos("4k4/R8/9/9/9/9/p8/9/9/3K4R w", "");
    for mb in [1, 4, 16, 64] {
        for visits in [1, 2, 7, 100, 333] {
            let params = SearchParams {
                minibatch_size: mb,
                ..SearchParams::default()
            };
            let r = search(&p, &mut UniformEvaluator, &params, visits);
            assert_eq!(r.stats.playouts, visits, "mb {mb}");
            let s: u32 = r.children.iter().map(|c| c.visits).sum();
            assert_eq!(s, visits - 1, "mb {mb} visits {visits}");
        }
    }
}
