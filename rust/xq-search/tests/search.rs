use xq_core::{encode_action, iccs_to_move, Position, RulesVersion, NUM_ACTIONS};
use xq_nn::{EvalOutput, Evaluator, RandomMlp, UniformEvaluator};
use xq_search::{pick_move, search, Rng, Search, SearchParams};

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

/// Tree reuse keeps the chosen subtree's statistics and the search continues exactly.
#[test]
fn tree_reuse_keeps_subtree_and_budget() {
    let p = Position::startpos(RulesVersion::V2);
    let mut ev = RandomMlp::new(5, 16, 8);
    let params = SearchParams {
        minibatch_size: 8,
        ..SearchParams::default()
    };
    let mut s = Search::new(&p, params);
    let r = s.run(&mut ev, 400);
    let best = r.best_action.unwrap();
    let kept = r.children.iter().find(|c| c.action == best).unwrap().visits;
    s.advance(best);
    assert_eq!(s.root_visits(), kept);
    let mut after = p.clone();
    let (f, t) = xq_core::decode_action(best);
    after.make_move(f, t);
    assert_eq!(s.root_position().to_fen(), after.to_fen());
    assert_eq!(s.root_position().game_ply(), 1);
    let r2 = s.run(&mut ev, 400);
    assert_eq!(r2.stats.playouts, 400);
    let sum: u32 = r2.children.iter().map(|c| c.visits).sum();
    assert_eq!(sum, 399);
    assert!(r2.root_orig_q.is_some());
    // a move never searched: fresh tree
    let unseen = r2.children.iter().find(|c| c.visits == 0).map(|c| c.action);
    if let Some(a) = unseen {
        s.advance(a);
        assert_eq!(s.root_visits(), 0);
    }
}

/// A repetition verdict cached inside the tree (cycle starting below the root, judged at
/// its 2nd occurrence) must be re-judged when the root moves past the cycle start: then the
/// cycle crosses the root and the same position is no longer terminal (it would take a 3rd
/// occurrence).
#[test]
fn tree_reuse_rejudges_cached_repetition_verdicts() {
    let root = pos("3k5/9/R8/9/9/9/9/9/9/5K3 w", "");
    let line = ["a7a9", "d9d8", "a9a8", "d8d9", "a8a9"].map(act).to_vec();
    let mut ev = Scripted(line.clone());
    let mut s = Search::new(&root, SearchParams::default());
    let r = s.run(&mut ev, 3000);
    assert!(r.stats.terminal_visits.get("perpetual_check").copied().unwrap_or(0) > 0);
    // after these 6 plies the root position repeats the 2-ply one (cycle start inside
    // the original tree): judged in the tree, cached as terminal
    let plies = ["a7a9", "d9d8", "a9a8", "d8d9", "a8a9", "d9d8"].map(act);
    for &a in &plies[..5] {
        s.advance(a);
    }
    // one ply before: the cached verdict sits on a root child. Its terminal visits leave
    // the tree, so every expanded node still has 1 + (children's visits) visits.
    let r5 = s.snapshot();
    let child_visits: u32 = r5.children.iter().map(|c| c.visits).sum();
    assert_eq!(s.root_visits(), 1 + child_visits);
    s.advance(plies[5]);
    assert!(s.root_position().outcome().is_none(), "a root-crossing 2-fold is not terminal");
    assert_eq!(s.root_visits(), 0, "the dropped verdict's visits are gone");
    // a small budget (less than the visits the verdict had) still searches and finds a move
    let r = s.run(&mut ev, 20);
    assert_eq!(r.stats.playouts, 20);
    assert!(s.root_children() > 0, "stale verdict dropped: the node is expanded now");
    assert!(r.best_action.is_some());
}

#[test]
fn root_noise_keeps_a_distribution() {
    let p = Position::startpos(RulesVersion::V2);
    let mut s = Search::new(&p, SearchParams::default());
    s.run(&mut RandomMlp::new(2, 16, 1), 1);
    let n = s.root_children();
    assert_eq!(n, 44);
    let mut noise = vec![0.0f32; n];
    noise[3] = 1.0;
    s.add_root_noise(&noise, 0.25);
    let r = s.snapshot();
    let sum: f32 = r.children.iter().map(|c| c.prior).sum();
    assert!((sum - 1.0).abs() < 1e-4);
    assert!(r.children[3].prior >= 0.25);
}

/// `apply_flat` (one flat buffer per batch, as xq-selfplay uses) searches exactly like `apply`.
#[test]
fn apply_flat_matches_apply() {
    let p = pos(
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w",
        "h2e2 h9g7",
    );
    let params = SearchParams {
        minibatch_size: 0,
        ..SearchParams::default()
    };
    let run = |flat: bool| {
        let mut ev = RandomMlp::new(11, 16, 8);
        let mut s = Search::new(&p, params.clone());
        while s.root_visits() < 300 {
            let leaves = s.gather(6, 300);
            if leaves.is_empty() {
                break;
            }
            let refs: Vec<&Position> = leaves.iter().map(|l| &l.pos).collect();
            if flat {
                let out = ev.evaluate_flat(&refs);
                assert_eq!(out.policy.len(), leaves.len() * NUM_ACTIONS);
                s.apply_flat(&leaves, &out.policy, &out.value);
            } else {
                let out = ev.evaluate(&refs);
                s.apply(&leaves, &out);
            }
        }
        s.snapshot()
    };
    let (a, b) = (run(false), run(true));
    assert_eq!(a.stats.playouts, 300);
    assert_eq!(a.best_action, b.best_action);
    assert_eq!(a.root_q, b.root_q);
    assert_eq!(a.pv, b.pv);
    let key = |r: &xq_search::SearchResult| -> Vec<(u16, u32, f32)> {
        r.children.iter().map(|c| (c.action, c.visits, c.q)).collect()
    };
    assert_eq!(key(&a), key(&b));
}
